
package com.signconnect.repository;

import java.util.List;

import org.springframework.data.jpa.repository.JpaRepository;

import com.signconnect.entity.QuizResult;

public interface QuizResultRepository
        extends JpaRepository<QuizResult, Long> {

    List<QuizResult> findByUserIdOrderByCompletedAtDesc(Long userId);

    List<QuizResult> findByUserIdAndLessonLessonIdOrderByCompletedAtDesc(
            Long userId,
            Long lessonId
    );
}
